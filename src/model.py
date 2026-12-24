
import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path


def load_model(model_path, device=None):

    # Select device
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    # Initialize ResNet18 architecture
    model = models.resnet18(weights=None)

    # Replace final classification layer
    model.fc = nn.Linear(model.fc.in_features, 4)

    # Load saved checkpoint
    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    # Move model to selected device
    model = model.to(device)

    # Set evaluation mode
    model.eval()

    return model, device
