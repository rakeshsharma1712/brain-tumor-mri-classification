
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import argparse
from pathlib import Path

from src.model import load_model


# Class mapping
IDX_TO_CLASS = {
    0: "glioma",
    1: "meningioma",
    2: "notumor",
    3: "pituitary"
}


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict(image_path, model_path):

    # Load model
    model, device = load_model(model_path)

    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    # Make prediction
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)

    probabilities = probabilities.cpu().numpy()[0]

    predicted_idx = int(probabilities.argmax())
    predicted_class = IDX_TO_CLASS[predicted_idx]
    confidence = float(probabilities[predicted_idx]) * 100

    print("\nPrediction Results")
    print("-" * 35)
    print(f"Predicted Class : {predicted_class}")
    print(f"Confidence      : {confidence:.2f}%")

    print("\nClass Probabilities:")
    for idx, class_name in IDX_TO_CLASS.items():
        print(f"{class_name:12}: {probabilities[idx] * 100:.2f}%")

    return predicted_class, confidence


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Brain Tumor MRI Classification"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to MRI image"
    )

    parser.add_argument(
        "--model",
        default="models/final_resnet18_artifacts/best_resnet18.pth",
        help="Path to trained model checkpoint"
    )

    args = parser.parse_args()

    predict(args.image, args.model)
