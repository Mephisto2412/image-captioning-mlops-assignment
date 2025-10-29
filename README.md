# Image Captioning MLOps Project

A complete MLOps pipeline for image captioning using CNN+LSTM architecture, deployed with Docker, CI/CD, and MLflow tracking.

## 🎯 Project Overview

This project demonstrates a full MLOps workflow for an image captioning system trained on the Flickr8k dataset. It includes:

- **Model**: CNN (ResNet50) + LSTM architecture
- **Dataset**: Flickr8k (8,000 images with 5 captions each)
- **MLOps Tools**: Git, Docker, Jenkins, MLflow, Flask, Nginx

## 🏗️ Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   GitHub    │────▶│   Jenkins    │────▶│   Docker    │
│  (Version   │     │   (CI/CD)    │     │ (Container) │
│   Control)  │     └──────────────┘     └─────────────┘
└─────────────┘              │                    │
                             ▼                    ▼
                     ┌──────────────┐     ┌─────────────┐
                     │    MLflow    │     │    Flask    │
                     │  (Tracking)  │     │    (API)    │
                     └──────────────┘     └─────────────┘
                                                  │
                                                  ▼
                                          ┌─────────────┐
                                          │    Nginx    │
                                          │ (Webserver) │
                                          └─────────────┘
```

## 📋 Prerequisites

- Python 3.9+
- Docker & Docker Compose
- Git
- Jenkins (optional, for CI/CD)
- CUDA-capable GPU (optional, for faster training)

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd image-captioning-mlops
```

### 2. Download Flickr8k Dataset

Due to licensing, you need to download Flickr8k manually:

1. Visit: https://www.kaggle.com/datasets/adityajn105/flickr8k
2. Download the dataset
3. Extract to `data/Flickr8k/` directory

Expected structure:
```
data/Flickr8k/
├── Images/
│   ├── 1000268201_693b08cb0e.jpg
│   └── ...
└── captions.txt
```

Or run:
```bash
python data/download_data.py
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Preprocess Data and Extract Features

```bash
# Preprocess captions
python src/data_preprocessing.py

# Extract image features
python src/feature_extraction.py
```

### 5. Train the Model

```bash
python src/train.py --epochs 20 --batch-size 32
```

### 6. Run with Docker Compose

```bash
docker-compose up --build
```

Access the application:
- Web App: http://localhost
- MLflow UI: http://localhost:5001

## 📁 Project Structure

```
image-captioning-mlops/
├── data/                      # Dataset directory
├── src/                       # Source code
│   ├── config.py             # Configuration
│   ├── data_preprocessing.py # Data preprocessing
│   ├── feature_extraction.py # CNN feature extraction
│   ├── model.py              # Model architecture
│   ├── train.py              # Training script
│   ├── evaluate.py           # Evaluation
│   └── inference.py          # Inference utilities
├── pipelines/                # ML pipelines
│   ├── training_pipeline.py # Training pipeline
│   └── inference_pipeline.py# Inference pipeline
├── app/                      # Flask application
│   ├── flask_app.py         # API server
│   └── templates/           # HTML templates
├── models/                   # Saved models
├── tests/                    # Unit tests
├── nginx/                    # Nginx configuration
├── Dockerfile               # Docker configuration
├── docker-compose.yml       # Docker Compose
├── Jenkinsfile              # CI/CD pipeline
└── requirements.txt         # Dependencies
```

## 🔧 Configuration

Edit `src/config.py` to customize:

- Model parameters (LSTM units, embedding dimensions)
- Training parameters (batch size, epochs, learning rate)
- Feature extraction model (ResNet50, VGG16, InceptionV3)
- MLflow tracking URI

## 🧪 Testing

Run unit tests:

```bash
pytest tests/ -v --cov=src --cov=app
```

## 📊 MLflow Tracking

MLflow tracks all experiments automatically. View the UI at:

```bash
mlflow ui --host 0.0.0.0 --port 5001
```

Tracked metrics:
- Training/validation loss and accuracy
- BLEU scores
- Model parameters and artifacts

## 🔄 CI/CD Pipeline

The Jenkins pipeline includes:

1. **Checkout**: Clone repository
2. **Setup**: Install dependencies
3. **Lint**: Code quality checks
4. **Test**: Run unit tests
5. **Train**: Train model (on main branch)
6. **Evaluate**: Calculate metrics
7. **Build**: Create Docker image
8. **Deploy**: Deploy with Docker Compose

### Setting up Jenkins

1. Install Jenkins
2. Install required plugins: Docker, Git
3. Create a new Pipeline project
4. Point to your repository and Jenkinsfile
5. Configure credentials if needed

## 🌐 API Endpoints

### Health Check
```bash
GET /health
```

### Generate Caption (Single Image)
```bash
POST /api/caption
Content-Type: multipart/form-data

Parameters:
- image: Image file
- beam_search: true/false (optional)
- beam_width: integer (optional, default: 3)
```

### Batch Caption Generation
```bash
POST /api/caption/batch
Content-Type: multipart/form-data

Parameters:
- images: Multiple image files
```

### Model Information
```bash
GET /api/info
```

## 📈 Model Performance

Expected metrics on Flickr8k:

- BLEU-1: ~0.55-0.60
- BLEU-2: ~0.35-0.40
- BLEU-3: ~0.25-0.30
- BLEU-4: ~0.15-0.20

## 🐳 Docker Commands

```bash
# Build image
docker build -t image-captioning-app .

# Run container
docker run -p 5000:5000 image-captioning-app

# Run with docker-compose
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

## 🔍 Troubleshooting

### Issue: Model takes too long to train
- Reduce batch size or number of epochs
- Use a smaller vocabulary size
- Use GPU acceleration

### Issue: Out of memory
- Reduce batch size
- Use smaller image size
- Extract and save features beforehand

### Issue: Docker build fails
- Ensure you have enough disk space
- Check Docker daemon is running
- Try building with `--no-cache`

## 📚 Technologies Used

- **Deep Learning**: TensorFlow/Keras, PyTorch
- **ML Pipeline**: Scikit-learn
- **MLOps**: MLflow, Docker, Jenkins
- **Web Framework**: Flask, Waitress
- **Web Server**: Nginx
- **Version Control**: Git/GitHub
- **Testing**: Pytest
- **Data Processing**: NumPy, Pandas, OpenCV

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is for educational purposes.

## 👥 Authors

- Your Name - MLOps Project

## 🙏 Acknowledgments

- Flickr8k dataset creators
- TensorFlow and Keras teams
- MLflow community
- Open source contributors

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Happy Captioning! 🖼️✨**