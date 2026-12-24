
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import io
import torch
from torchvision import transforms
from pathlib import Path
import sys

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.model import load_model

# Configuration
MODEL_PATH = PROJECT_ROOT / "models" / "final_resnet18_artifacts" / "best_resnet18.pth"

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

# Load model
model, device = load_model(MODEL_PATH)

# Image preprocessing - same as training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

app = FastAPI(
    title="Brain Tumor Classification API",
    description="Educational Brain MRI Classification using ResNet18",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Brain Tumor Classification API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "ResNet18",
        "device": str(device)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]

        predicted_index = torch.argmax(probabilities).item()

        return {
            "predicted_class": CLASS_NAMES[predicted_index],
            "confidence": round(
                probabilities[predicted_index].item() * 100, 2
            ),
            "probabilities": {
                CLASS_NAMES[i]: round(probabilities[i].item() * 100, 2)
                for i in range(len(CLASS_NAMES))
            }
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
