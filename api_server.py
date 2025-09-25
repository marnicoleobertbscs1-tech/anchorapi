import uvicorn
import torch
import io
import datetime
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pymongo import MongoClient

# --- 1. CREATE APP + CORS ---
app = FastAPI(title="Wall Scanner API")

# Allow your Flutter web app origin
origins = [
    "http://anchoraitest.netlify.app"
    "http://localhost:56319",   # Flutter dev server
    "http://127.0.0.1:56319",
    "http://192.168.254.102:56319",  # your new IP
    "http://192.168.254.107:56319",  # keep old IP just in case
    "*"  # TEMP for testing; remove in production
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,  # "*" = all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. IMPORT MODEL CODE ---
try:
    from test1mongoAI import (
        get_model,
        CATEGORIES,
        display_names,
        prediction_transform,
        MODEL_NAME
    )
except ImportError:
    print("FATAL ERROR: Could not import from test1mongoAI.py")
    exit()

# --- 3. CONFIGURATION & MODEL LOADING ---
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = sorted(CATEGORIES)
NUM_CLASSES = len(CLASS_NAMES)

print("Loading Wall Scanner model...")
model = get_model(num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_NAME, map_location=DEVICE))
model.to(DEVICE)
model.eval()
print(f"Model {MODEL_NAME} loaded successfully on {DEVICE}.")

# --- 4. MONGODB CONNECTION ---
try:
    client = MongoClient("mongodb://localhost:27017/")
    db = client["wall_scanner_db"]
    prediction_logs = db["predictions"]
    client.server_info()
    print("Connected to MongoDB server at localhost:27017.")
except Exception as e:
    print("FATAL ERROR: Could not connect to MongoDB.")
    print(e)
    exit()

# --- 5. PREDICTION FUNCTION ---
def run_prediction_on_image(image_bytes: bytes):
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return None, None, 0.0

    image_tensor = prediction_transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)

        predicted_class_name = CLASS_NAMES[predicted_idx.item()]
        confidence_score = confidence.item()

    if predicted_class_name == 'not_wall':
        display_text = "Please scan a wall"
    else:
        display_text = display_names.get(predicted_class_name, predicted_class_name)

    return display_text, predicted_class_name, confidence_score

# --- 6. API ENDPOINT ---
@app.post("/predict")
async def predict_image_endpoint(file: UploadFile = File(...)):
    image_bytes = await file.read()
    display_result, raw_class, confidence = run_prediction_on_image(image_bytes)

    if display_result is None:
        raise HTTPException(status_code=400, detail="Invalid image file uploaded.")

    log_entry = {
        "filename": file.filename,
        "prediction_raw": raw_class,
        "prediction_display": display_result,
        "confidence": confidence,
        "timestamp": datetime.datetime.utcnow()
    }

    try:
        prediction_logs.insert_one(log_entry)
        log_status = "Logged to MongoDB"
    except Exception as e:
        log_status = f"Failed to log to MongoDB: {e}"

    return {
        "prediction": display_result,
        "confidence_percent": f"{confidence:.2%}",
        "log_status": log_status
    }

# --- 7. RUN SERVER ---
if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8080,
    )
