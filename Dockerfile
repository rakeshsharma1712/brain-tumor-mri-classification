
FROM python:3.12-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better layer caching
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY src/ ./src/
COPY deployment/ ./deployment/
COPY models/final_resnet18_artifacts/best_resnet18.pth ./models/final_resnet18_artifacts/best_resnet18.pth

# Expose API port
EXPOSE 8000

# Start FastAPI
CMD ["uvicorn", "deployment.main:app", "--host", "0.0.0.0", "--port", "8000"]
