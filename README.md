# Wine Quality Classification - MLOps Project

A machine learning operations (MLOps) project for classifying wine quality using logistic regression with MLflow experiment tracking and Docker containerization.

## Project Overview

This project builds and deploys a binary wine quality classifier that predicts whether red wine quality is above or below a threshold (>5). The model is trained on the UCI Wine Quality dataset and uses MLflow for experiment tracking and model registration.

## Project Structure

```
mlops-wine/
├── docker-compose.yml      # Docker Compose configuration
├── docker/
│   └── Dockerfile         # Container image definition
├── data/
│   └── winequality-red.csv # Training dataset
├── training/
│   └── train.py          # Model training script
├── inference/
│   └── app.py            # Flask inference application
└── README.md             # This file
```

## Setup & Installation

### Prerequisites
- Python 3.8+
- Docker & Docker Compose (optional)
- MLflow

### Local Setup

1. **Create virtual environment:**
   ```bash
   python -m venv venv
   .\venv\Scripts\Activate.ps1  # Windows
   source venv/bin/activate      # Linux/Mac
   ```

2. **Install dependencies:**
   ```bash
   pip install scikit-learn pandas mlflow flask
   ```

3. **Start MLflow tracking server (optional):**
   ```bash
   mlflow ui
   ```

### Docker Setup

```bash
docker-compose up --build
```

## Usage

### Training

Run the training script:
```bash
python training/train.py
```

This will:
- Load and preprocess the wine quality dataset
- Split data into train/test sets (80/20)
- Train a logistic regression model with standard scaling
- Log metrics, parameters, and model to MLflow
- Register the model as "WineQualityClassifier"

**Output metrics:**
- Accuracy
- F1-score

### Inference

Start the Flask inference app:
```bash
python inference/app.py
```

## Dataset

- **Source:** UCI Machine Learning Repository - Wine Quality Dataset
- **File:** `data/winequality-red.csv`
- **Features:** 11 physicochemical properties of red wine
- **Target:** Binary classification (quality > 5 = 1, else = 0)

## Model

- **Algorithm:** Logistic Regression
- **Preprocessing:** Standard Scaling (zero mean, unit variance)
- **Framework:** scikit-learn

## Experiment Tracking

All training runs are tracked with MLflow:
- Parameters: dataset info, model hyperparameters
- Metrics: accuracy, F1-score
- Models: registered with versioning

Access MLflow UI at `http://localhost:5000` (default)

## Docker Deployment

Build and run with Docker Compose:
```bash
docker-compose up
```

All services will be containerized and orchestrated automatically.
