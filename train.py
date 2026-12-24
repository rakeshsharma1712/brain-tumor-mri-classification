
import os
import time
import json
import hashlib
import random
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import StratifiedGroupKFold


# --------------------------------------------------
# 1. Reproducibility
# --------------------------------------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# 2. Dataset
# --------------------------------------------------

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

CLASS_TO_IDX = {
    name: idx for idx, name in enumerate(CLASS_NAMES)
}


class BrainTumorDataset(Dataset):

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):

        image = Image.open(
            self.image_paths[index]
        ).convert("RGB")

        label = CLASS_TO_IDX[self.labels[index]]

        if self.transform:
            image = self.transform(image)

        return image, label


# --------------------------------------------------
# 3. SHA256 hash
# --------------------------------------------------

def get_file_hash(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# 4. Load image paths and create leakage-aware split
# --------------------------------------------------

def prepare_data(data_dir, seed):

    training_dir = Path(data_dir) / "Training"

    if not training_dir.exists():
        raise FileNotFoundError(
            f"Training directory not found: {training_dir}"
        )

    image_paths = []
    image_labels = []

    for class_name in CLASS_NAMES:

        class_dir = training_dir / class_name

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Class directory not found: {class_dir}"
            )

        for path in sorted(class_dir.iterdir()):

            if path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                image_paths.append(str(path))
                image_labels.append(class_name)

    paths_array = np.array(image_paths)
    labels_array = np.array(image_labels)

    groups = np.array([
        get_file_hash(path) for path in image_paths
    ])

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed
    )

    train_idx, val_idx = next(
        splitter.split(
            paths_array,
            labels_array,
            groups=groups
        )
    )

    X_train = paths_array[train_idx].tolist()
    X_val = paths_array[val_idx].tolist()

    y_train = labels_array[train_idx].tolist()
    y_val = labels_array[val_idx].tolist()

    # Verify exact duplicate isolation
    train_hashes = set(groups[train_idx])
    val_hashes = set(groups[val_idx])

    overlap = train_hashes.intersection(val_hashes)

    if overlap:
        raise RuntimeError(
            "Exact duplicate groups found across train and validation!"
        )

    print("\nDataset Summary")
    print("-" * 40)
    print("Total images:", len(image_paths))
    print("Unique SHA256 groups:", len(set(groups)))
    print("Training images:", len(X_train))
    print("Validation images:", len(X_val))
    print("Exact duplicate groups across splits:", len(overlap))

    print("\nClass Distribution")

    for class_name in CLASS_NAMES:
        print(
            f"{class_name:12} "
            f"Train: {y_train.count(class_name):4} | "
            f"Validation: {y_val.count(class_name):4}"
        )

    return X_train, X_val, y_train, y_val


# --------------------------------------------------
# 5. Training and validation transforms
# --------------------------------------------------

def get_transforms():

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    return train_transform, val_transform


# --------------------------------------------------
# 6. Training function
# --------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


# --------------------------------------------------
# 7. Validation function
# --------------------------------------------------

def validate_one_epoch(model, loader, criterion, device):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total


# --------------------------------------------------
# 8. Main training workflow
# --------------------------------------------------

def main(args):

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nDevice:", device)

    if device.type == "cpu":
        print(
            "WARNING: CPU training may take considerable time."
        )

    # Prepare data
    X_train, X_val, y_train, y_val = prepare_data(
        args.data_dir,
        args.seed
    )

    train_transform, val_transform = get_transforms()

    train_dataset = BrainTumorDataset(
        X_train, y_train, train_transform
    )

    val_dataset = BrainTumorDataset(
        X_val, y_val, val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    # Initialize pretrained ResNet18
    print("\nLoading pretrained ResNet18...")

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASS_NAMES)
    )

    model = model.to(device)

    # Loss
    criterion = nn.CrossEntropyLoss()

    # Differential learning rates
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    p for name, p in model.named_parameters()
                    if not name.startswith("fc.")
                ],
                "lr": 0.0001
            },
            {
                "params": model.fc.parameters(),
                "lr": 0.001
            }
        ],
        weight_decay=0.0001
    )

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    # Training loop
    for epoch in range(args.epochs):

        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_acc = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        # Save best checkpoint based on validation loss
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            checkpoint = {
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "architecture": "ResNet18",
                "num_classes": len(CLASS_NAMES),
                "class_to_idx": CLASS_TO_IDX,
                "epoch": epoch + 1,
                "validation_loss": val_loss,
                "validation_accuracy": val_acc
            }

            torch.save(
                checkpoint,
                output_dir / "best_resnet18.pth"
            )

        elapsed = time.time() - start_time

        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"Time: {elapsed:.1f}s | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

    # Save training history
    with open(output_dir / "training_history.json", "w") as file:
        json.dump(history, file, indent=4)

    print("\nTraining completed!")
    print("Best validation loss:", round(best_val_loss, 4))
    print("Checkpoint saved:", output_dir / "best_resnet18.pth")


# --------------------------------------------------
# 9. Command-line arguments
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Brain Tumor Classification - ResNet18"
    )

    parser.add_argument(
        "--data-dir",
        default="data",
        help="Dataset directory containing Training folder"
    )

    parser.add_argument(
        "--output-dir",
        default="models/training_runs/resnet18",
        help="Directory to save training artifacts"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=15
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    main(args)
