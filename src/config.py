"""Configuration file for the image captioning project."""

import os
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "Flickr8k"
IMAGES_DIR = DATA_DIR / "Images"
CAPTIONS_FILE = DATA_DIR / "captions.txt"
MODELS_DIR = BASE_DIR / "models"
MLRUNS_DIR = BASE_DIR / "mlruns"

# Create directories if they don't exist
MODELS_DIR.mkdir(exist_ok=True)
MLRUNS_DIR.mkdir(exist_ok=True)

# Model parameters
IMAGE_SIZE = (224, 224)
EMBEDDING_DIM = 128
LSTM_UNITS = 256
VOCAB_SIZE = 5000
MAX_CAPTION_LENGTH = 40
DENSE_DIM = 512

# Training parameters
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

# Feature extraction
FEATURE_EXTRACTION_MODEL = "ResNet50"  # Options: ResNet50, VGG16, InceptionV3

# MLflow configuration
# MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
# MLFLOW_EXPERIMENT_NAME = "image-captioning-experiment"
MLFLOW_TRACKING_URI = "file:./mlruns"
MLFLOW_EXPERIMENT_NAME = "image-captioning-experiment"


# Flask configuration
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "False").lower() == "true"

# Preprocessing
START_TOKEN = "<start>"
END_TOKEN = "<end>"
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"

# Model file names
ENCODER_MODEL_FILE = MODELS_DIR / "encoder_model.h5"
DECODER_MODEL_FILE = MODELS_DIR / "decoder_model.h5"
TOKENIZER_FILE = MODELS_DIR / "tokenizer.pkl"
FEATURES_FILE = MODELS_DIR / "features.pkl"

# Evaluation metrics
METRICS = ["bleu", "meteor", "cider"]