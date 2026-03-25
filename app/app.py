# app/app.py

import os
import uuid
import shutil
import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, HttpUrl
from ultralytics import YOLO

# =========================
# CONFIG
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "model", "best.pt")
UPLOAD_DIR = os.path.join(BASE_DIR, "app", "uploads")
RESULTS_DIR = os.path.join(BASE_DIR, "app", "results")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# =========================
# APP + MODEL INIT
# =========================
# Initialize FastAPI app and load YOLO model at startup to avoid reloading on every request. This way, the model is loaded once and can be reused for all predictions, improving performance.
app = FastAPI(title="Helmet Detection API", description="YOLOv8 REST API for helmet detection")

# Load YOLO model once at startup
try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f" Could not load YOLO model from {MODEL_PATH}. Error: {e}")


# =========================
# RESPONSE MODELS
# =========================
# This code defines a response schema for your API using Pydantic, which is commonly used with FastAPI to validate and structure data.
# PredictionResponse → Name of the response model
# BaseModel → Comes from Pydantic
# It tells FastAPI: “Whenever I send a response, it should follow this structure”
class PredictionResponse(BaseModel):
    filename: str # The original name of the uploaded file
    detections: list # A list of detected objects, where each object is a dictionary containing class_id, label, confidence, and bounding box coordinates
    result_url: HttpUrl # A URL where the annotated image with detections can be accessed


# =========================
# ROOT ENDPOINT
# =========================
@app.get("/")
async def root():
    return {"message": " Helmet Detection API is running! Visit /docs for Swagger UI."}


# =========================
# PREDICT ENDPOINT
# =========================
# response_model=PredictionResponse → Ensures response follows your Pydantic schema
# This endpoint will: Accept an image, Return predictions in structured JSON
@app.post("/predict/", response_model=PredictionResponse)
# async → allows non-blocking execution (important for performance)
# UploadFile → optimized file handling (better than raw bytes)
# File(...) → makes file required
async def predict(file: UploadFile = File(...)):
    # Validate file type
    if not file.content_type.startswith("image/"):
        # What is file.content_type? It is a string that indicates the media type of the uploaded file, such as "image/jpeg" for JPEG images or "image/png" for PNG images. By checking if it starts with "image/", we ensure that only image files are accepted for processing. If the uploaded file is not an image, we raise an HTTPException with a 400 status code and a message indicating that only image files are supported. This validation step helps prevent errors during inference and ensures that the API is used correctly.
        raise HTTPException(status_code=400, detail="Only image files are supported")

    # Save uploaded file
    # Generates a unique ID
    # Prevents file overwrite
    # Saves file to disk in binary mode
    file_id = str(uuid.uuid4())[:8]
    input_path = os.path.join(UPLOAD_DIR, f"{file_id}.jpg")
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Run YOLO prediction
    try:
        # source=input_path → input image
        # conf=0.25 → confidence threshold (only predictions above 25%)
        # save=False → don’t save output automatically
        results = model.predict(source=input_path, save=False, conf=0.25)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    # Process results
    detections = []
    pred_obj = results[0] # YOLO returns a list → take first image result
    # Each box contains: cordinates (x1, y1, x2, y2), confidence score, class ID
    for box in pred_obj.boxes:
        # Extract coordinates, confidence, and class ID from the prediction result
        x1, y1, x2, y2 = map(float, box.xyxy[0])
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        # Append detection info to the list, including class ID, label (name), confidence score, and bounding box coordinates
        detections.append({
            "class_id": cls_id,
            "label": model.names[cls_id],
            "confidence": round(conf, 3),
            "box": [x1, y1, x2, y2]
        })

    # Save annotated image
    # pred_obj.plot() → returns the original image with predicted boxes drawn on it
    # Saves the annotated image to the results directory with a name like {file_id}_result
    annotated_img = pred_obj.plot()
    result_filename = f"{file_id}_result.jpg"
    result_path = os.path.join(RESULTS_DIR, result_filename)
    # cv2.imwrite() → saves the annotated image as a JPEG file in the results directory, making it accessible for download via the API. The result_path variable specifies the full path where the annotated image will be saved, and result_filename is used to construct the URL for accessing the image later.
    cv2.imwrite(result_path, annotated_img)

    # Return response with a URL to fetch annotated image
    return PredictionResponse(
        filename=file.filename,
        detections=detections,
        result_url=f"http://127.0.0.1:8000/download/{result_filename}"
    )

# =========================
# DOWNLOAD ENDPOINT
# =========================
@app.get("/download/{image_name}")
async def download_result(image_name: str):
    path = os.path.join(RESULTS_DIR, image_name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Result not found")
    # FileResponse → FastAPI utility to send files as responses, with appropriate headers for downloading. It takes the file path, media type (MIME type), and a filename for the download. In this case, it serves the annotated image as a JPEG file when the user accesses the download URL provided in the prediction response.
    return FileResponse(path, media_type="image/jpeg", filename=image_name)