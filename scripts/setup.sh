#!/bin/bash

# Setup script for Image Captioning MLOps Project

set -e

echo "====================================="
echo "Image Captioning MLOps Setup"
echo "====================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Python version
echo -e "\n${YELLOW}Checking Python version...${NC}"
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment
echo -e "\n${YELLOW}Creating virtual environment...${NC}"
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
echo -e "\n${YELLOW}Upgrading pip...${NC}"
pip install --upgrade pip

# Install requirements
echo -e "\n${YELLOW}Installing dependencies...${NC}"
pip install -r requirements.txt

# Download NLTK data
echo -e "\n${YELLOW}Downloading NLTK data...${NC}"
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

# Create necessary directories
echo -e "\n${YELLOW}Creating project directories...${NC}"
mkdir -p data/Flickr8k/Images
mkdir -p models
mkdir -p mlruns
mkdir -p app/uploads

# Check if dataset exists
if [ ! -f "data/Flickr8k/captions.txt" ]; then
    echo -e "\n${RED}Dataset not found!${NC}"
    echo "Please download Flickr8k dataset from:"
    echo "https://www.kaggle.com/datasets/adityajn105/flickr8k"
    echo "Extract to: data/Flickr8k/"
else
    echo -e "\n${GREEN}Dataset found!${NC}"
    image_count=$(ls data/Flickr8k/Images/*.jpg 2>/dev/null | wc -l)
    echo "Number of images: $image_count"
fi

# Check Docker installation
echo -e "\n${YELLOW}Checking Docker installation...${NC}"
if command -v docker &> /dev/null; then
    echo -e "${GREEN}Docker is installed${NC}"
    docker --version
else
    echo -e "${RED}Docker is not installed${NC}"
    echo "Please install Docker from: https://docs.docker.com/get-docker/"
fi

# Check Docker Compose installation
if command -v docker-compose &> /dev/null; then
    echo -e "${GREEN}Docker Compose is installed${NC}"
    docker-compose --version
else
    echo -e "${RED}Docker Compose is not installed${NC}"
fi

echo -e "\n${GREEN}====================================="
echo "Setup completed!"
echo "=====================================${NC}"

echo -e "\nNext steps:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Download Flickr8k dataset if not already done"
echo "3. Preprocess data: python src/data_preprocessing.py"
echo "4. Extract features: python src/feature_extraction.py"
echo "5. Train model: python src/train.py"
echo "6. Run application: docker-compose up --build"

echo -e "\n${YELLOW}Happy coding!${NC}"