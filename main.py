from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch
import torchvision.transforms as transforms
from torchvision import models
import torch.nn as nn
from PIL import Image
import cv2
import numpy as np
import io
import os
import base64

app = FastAPI(title="Kidney Stone Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://kidney-stone-frontend.vercel.app"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load('model/kidney_model.pth', map_location='cpu'))
    model.eval()
    return model

model = load_model()
CLASS_NAMES = ['no_stone', 'stone']

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def detect_stones_opencv(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    original = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 180, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    stone_locations = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 1500 and area < 20000:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(original, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cx, cy = x + w//2, y + h//2
            cv2.circle(original, (cx, cy), 5, (0, 255, 0), -1)
            stone_locations.append({
                "x": int(x), "y": int(y),
                "width": int(w), "height": int(h),
                "center_x": int(cx), "center_y": int(cy),
                "area": int(area)
            })
    _, buffer = cv2.imencode('.jpg', original)
    annotated_b64 = base64.b64encode(buffer).decode('utf-8')
    return stone_locations, annotated_b64

@app.get("/")
def home():
    return {"message": "Kidney Stone Detection API is running!"}

@app.post("/detect/")
async def detect_kidney_stone(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Image file matrame upload cheyyi!")
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        predicted_class = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class].item()
    prediction = CLASS_NAMES[predicted_class]
    stone_detected = prediction == 'stone'
    stone_locations = []
    annotated_image = None
    if stone_detected:
        stone_locations, annotated_image = detect_stones_opencv(image_bytes)
    return {
        "stone_detected": stone_detected,
        "prediction": prediction,
        "confidence": round(confidence * 100, 2),
        "confidence_scores": {
            "no_stone": round(probabilities[0].item() * 100, 2),
            "stone": round(probabilities[1].item() * 100, 2),
        },
        "stone_count": len(stone_locations),
        "stone_locations": stone_locations,
        "annotated_image": annotated_image,
        "severity": (
            "High" if len(stone_locations) > 3
            else "Medium" if len(stone_locations) > 1
            else "Low" if stone_detected
            else "None"
        )
    }

@app.get("/health/")
def health():
    return {"status": "healthy", "model_loaded": True}
