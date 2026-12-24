<p align="center">
  <img src="images/project-cover.png"
       alt="Brain Tumor MRI Classification"
       width="100%">
</p>

# Brain Tumor Classification using Deep Learning

## 1. Project Overview

This project focuses on developing a deep learning model to classify brain MRI images into four categories:

- Glioma
- Meningioma
- No Tumor
- Pituitary

The project uses PyTorch and Transfer Learning with ResNet18. A custom CNN model is also developed as a baseline for comparison.

The objective is to build an end-to-end deep learning solution covering data exploration, preprocessing, model development, evaluation, reproducibility, API development, containerization, and cloud deployment.

> **Disclaimer:** This project is intended for educational and research purposes only. It is not a medical diagnostic tool and must not be used for clinical decisions.

---

## 2. Dataset

**Dataset:** [Brain Tumor MRI Dataset – Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

**License:** CC BY 4.0

The dataset contains 7,200 MRI images across four classes.

| Dataset Split | Images per Class | Total Images |
|---|---:|---:|
| Training | 1,400 | 5,600 |
| Testing | 400 | 1,600 |
| **Total** | | **7,200** |

### Data Quality and Leakage Analysis

The following checks were performed:

- Inspected all 7,200 images.
- Analyzed image dimensions and image modes.
- Checked for corrupted images.
- Identified exact duplicate images using SHA256 hashing.
- Identified 153 duplicate groups in the original dataset.
- Found no exact duplicate groups across the original Training and Testing folders.
- Used SHA256-based grouping with StratifiedGroupKFold for the training-validation split.

The final development split contained:

| Split | Images |
|---|---:|
| Training | 4,481 |
| Validation | 1,119 |
| Testing | 1,600 |

Exact duplicate groups were not allowed to cross the training-validation boundary.

Perceptual hash analysis was also performed to identify potential near-duplicate images. Similarity detected through perceptual hashing does not necessarily mean that two images are duplicates.

---

## 3. Exploratory Data Analysis (EDA)

EDA covered the following areas:

- Class-wise image distribution.
- MRI image visualization.
- Image dimensions and channel analysis.
- Image integrity and corrupted image checks.
- Exact duplicate detection using SHA256.
- Perceptual hash analysis for potential near-duplicates.

### Image Processing

Most images were 512 × 512 pixels, although image dimensions varied.

The preprocessing pipeline included:

- Converting images to RGB.
- Resizing images to 224 × 224 pixels.
- Converting images to tensors.
- Normalizing images using ImageNet mean and standard deviation.

Training data augmentation included random horizontal flipping and random rotation.

---

## 4. Model Development

Two deep learning architectures were evaluated.

### 4.1 Custom CNN

A custom Convolutional Neural Network was developed using:

- Convolutional layers.
- Batch Normalization.
- ReLU activation.
- Max Pooling.
- Adaptive Average Pooling.
- Dropout.
- Fully connected classification layer.

The model contains approximately 390,404 trainable parameters.

### 4.2 ResNet18 – Transfer Learning

A pretrained ImageNet ResNet18 model was fine-tuned for four-class brain MRI classification.

Training configuration:

| Parameter | Value |
|---|---|
| Architecture | ResNet18 |
| Pretrained Weights | ImageNet |
| Input Size | 224 × 224 |
| Batch Size | 32 |
| Epochs | 15 |
| Loss Function | CrossEntropyLoss |
| Optimizer | AdamW |
| Backbone Learning Rate | 0.0001 |
| FC Learning Rate | 0.001 |
| Weight Decay | 0.0001 |
| Model Selection | Minimum Validation Loss |

The final classification layer was replaced with a four-output fully connected layer.

---

## 5. Model Evaluation

### 5.1 Model Comparison

| Metric | Custom CNN | ResNet18 |
|---|---:|---:|
| Parameters | 390,404 | ~11.18M |
| Validation Accuracy | 85.34% | 98.57% |
| Testing Accuracy | 75.62% | **94.56%** |
| Macro Precision | 81.19% | **94.93%** |
| Macro Recall | 75.63% | **94.56%** |
| Macro F1 Score | 75.66% | **94.42%** |

ResNet18 was selected as the final model because of its superior validation and testing performance.

### 5.2 Final ResNet18 Test Results

| Metric | Result |
|---|---:|
| Total Test Images | 1,600 |
| Correct Predictions | 1,513 |
| Incorrect Predictions | 87 |
| Testing Accuracy | **94.56%** |
| Macro Precision | 94.93% |
| Macro Recall | 94.56% |
| Macro F1 Score | 94.42% |

### 5.3 Class-wise Performance

| Class | Precision | Recall | F1 Score |
|---|---:|---:|---:|
| Glioma | 99.38% | 80.75% | 89.10% |
| Meningioma | 90.78% | 98.50% | 94.48% |
| No Tumor | 91.53% | 100.00% | 95.58% |
| Pituitary | 98.02% | 99.00% | 98.51% |

Glioma had the lowest recall and was the main source of misclassification.

---

## 6. Project Structure

```text
Capstone1_MRI_Brain/
│
├── data/
│   ├── Training/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   │
│   └── Testing/
│       ├── glioma/
│       ├── meningioma/
│       ├── notumor/
│       └── pituitary/
│
├── models/
│   └── final_resnet18_artifacts/
│       ├── best_resnet18.pth
│       ├── classification_report.json
│       ├── confusion_matrix.csv
│       ├── metrics.json
│       └── model_metadata.json
│
├── notebooks/
│   └── Capstone1_BrainMRI.ipynb
│
├── src/
│   └── model.py
│
├── deployment/
│
├── videos/
│
├── predict.py
├── train.py
├── requirements.txt
└── README.md
```

**Note:** The dataset is excluded from GitHub because of its size. Users can download it separately from Kaggle.

Additional files such as `Dockerfile`, API source code, and deployment configuration will be added as the deployment phase is completed.

---

## 7. Installation and Setup

### Prerequisites

- Python 3.12
- Git
- VS Code or PyCharm
- Docker Desktop (for container deployment)

### Clone the Repository

```bash
git clone https://github.com/rakeshsharma1712/brain-tumor-mri-classification.git

cd brain-tumor-mri-classification
```

### Create a Virtual Environment

Windows:

```powershell
python -m venv brain_env

brain_env\Scripts\activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

---

## 8. Dataset Download Instructions

Download the dataset from:

[Brain Tumor MRI Dataset – Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

Extract the downloaded dataset into the project's `data/` directory.

Expected folder structure:

```text
data/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
│
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

---

## 9. Model Prediction

The saved ResNet18 model can be used to classify an individual MRI image.

Run:

```bash
python predict.py --image "data/Testing/glioma/Te-gl_105.jpg"
```

The prediction script returns:

- Predicted class.
- Confidence score.
- Probability distribution across all four classes.

Example output format:

```text
Predicted Class : glioma
Confidence      : 99.71%

Class Probabilities:
glioma      : 99.71%
meningioma  : 0.29%
notumor     : 0.00%
pituitary   : 0.00%
```

The values above illustrate the output format only; actual predictions depend on the input image.

---

## 10. Model Training

The Python training script supports reproducible model training.

Run:

```bash
python train.py --epochs 15
```

View available training options:

```bash
python train.py --help
```

Available parameters include:

| Parameter | Description |
|---|---|
| `--data-dir` | Dataset directory |
| `--output-dir` | Model output directory |
| `--epochs` | Number of training epochs |
| `--batch-size` | Training batch size |
| `--num-workers` | DataLoader workers |
| `--seed` | Random seed |

The training script saves the best model checkpoint and training history in the configured output directory.

For GPU-based training, Google Colab with a compatible CUDA-enabled PyTorch environment was used.

---


## 11. API Deployment – FastAPI

A REST API was developed using FastAPI to serve the trained ResNet18 brain tumor classification model.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome/status message |
| GET | `/health` | Health check and model status |
| POST | `/predict` | Upload MRI image and get prediction |

### Prediction Capabilities

- Accepts MRI images through file upload.
- Loads the trained ResNet18 model checkpoint.
- Preprocesses the uploaded image.
- Classifies images into four categories:
  - Glioma
  - Meningioma
  - No Tumor
  - Pituitary
- Returns the predicted class, confidence score, and class-wise probabilities.

### Health Check Response

The API health endpoint returned the following response during testing:

```json
{
  "status": "healthy",
  "model": "ResNet18",
  "device": "cpu"
}
```

**Technologies:** Python, FastAPI, Uvicorn, PyTorch.

## 12. Docker Deployment

The FastAPI application was successfully containerized and tested using Docker.

### Docker Image Configuration

| Configuration | Value |
|---|---|
| Docker Image | `brain-tumor-api:v1` |
| Container Name | `brain-tumor-container` |
| Container Port | `8000` |
| Application Port | `8000` |

### Build Docker Image

Run from the project root:

```powershell
docker build -t brain-tumor-api:v1 .
```

### Run Docker Container

```powershell
docker run -d -p 8000:8000 --name brain-tumor-container brain-tumor-api:v1
```

### Test the API

Swagger documentation:

```text
http://localhost:8000/docs
```

Health check:

```text
http://localhost:8000/health
```

The Docker container was successfully tested with the FastAPI application and trained ResNet18 model.

## 13. Cloud Deployment – AWS ECS and ECR

The Brain Tumor MRI Classification API was successfully deployed and tested on AWS using Amazon Elastic Container Registry (ECR) and Amazon ECS Express.

### AWS Deployment Configuration

| Configuration | Value |
|---|---|
| Cloud Provider | Amazon Web Services |
| AWS Region | Asia Pacific (Mumbai) – `ap-south-1` |
| Container Registry | Amazon ECR |
| Container Service | Amazon ECS Express |
| ECR Repository | `brain-tumor-api` |
| Docker Image Tag | `v1` |
| ECS Service | `brain-tumor-api-d7cd` |
| Container Port | `8000` |

### Amazon ECR Image

The Docker image was successfully built, tagged, and pushed to Amazon ECR.

```text
203535410101.dkr.ecr.ap-south-1.amazonaws.com/brain-tumor-api:v1
```

### Cloud Deployment Verification

The AWS-hosted API was successfully tested:

- Public API endpoint responded successfully.
- Health endpoint returned `healthy`.
- ResNet18 model loaded successfully on CPU.
- MRI image upload and prediction were tested successfully.
- A meningioma MRI image was correctly classified as `meningioma` with 93% confidence.

### AWS Deployment – Video Demonstration

A video recording of the AWS deployment and testing process is available in this repository.

**[Watch AWS Deployment Testing](videos/aws-deployment-testing.mp4)**

The demonstration covers:

- AWS ECS Express deployment.
- Docker image deployment using Amazon ECR.
- Public API health check.
- MRI image upload through the prediction API.
- Brain tumor classification result from the deployed ResNet18 model.

### AWS Resource Cleanup

After successful deployment and testing, AWS runtime resources were removed to avoid ongoing infrastructure costs.

Cleanup activities included:

- ECS Express service deleted.
- Associated CloudWatch log group deleted.
- ECS task definition deregistered.
- Amazon ECR repository and Docker image retained.

### Deployment Status

**Successfully deployed and tested.** The AWS runtime resources were subsequently removed after verification. The ECR repository and Docker image were retained for future deployment.

The video demonstration is preserved in the GitHub repository as deployment evidence.


## 14. Reproducibility and Model Artifacts

The project maintains the following artifacts:

- Training notebook.
- Python training script.
- Trained model checkpoint.
- Model metadata.
- Classification report.
- Confusion matrix.
- Training history.

The training-validation split uses SHA256-based image grouping and a fixed random seed to prevent exact duplicate images from crossing the split boundary.

---

## 15. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Machine Learning Utilities | Scikit-learn |
| Image Processing | Pillow |
| Development | VS Code, Google Colab |
| Version Control | Git, GitHub |
| API | FastAPI (planned) |
| Containerization | Docker (planned) |
| Cloud | AWS (planned) |

---

## 16. Limitations and Future Improvements

- Improve glioma recall and reduce confusion between glioma and meningioma.
- Evaluate additional architectures such as EfficientNet and DenseNet.
- Perform more extensive hyperparameter tuning.
- Add automated API test coverage.
- Improve model explainability using Grad-CAM.
- Add CI/CD automation for model and API deployment.
- Complete container and cloud deployment.

---

## 17. Acknowledgements

Dataset provided by the Kaggle community:

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

Dataset license: CC BY 4.0.

---

## Project Summary

| Item | Details |
|---|---|
| Project | Brain Tumor Classification |
| Framework | PyTorch |
| Final Model | ResNet18 |
| Number of Classes | 4 |
| Total Images | 7,200 |
| Testing Accuracy | **94.56%** |
| Macro F1 Score | **94.42%** |
