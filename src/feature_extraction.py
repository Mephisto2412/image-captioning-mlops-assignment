"""Feature extraction from images using pre-trained CNN models."""

import pickle
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image

import tensorflow as tf
from tensorflow.keras.applications import ResNet50, VGG16, InceptionV3
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
from tensorflow.keras.applications.inception_v3 import preprocess_input as inception_preprocess
from tensorflow.keras.models import Model

from config import (
    IMAGES_DIR, IMAGE_SIZE, FEATURE_EXTRACTION_MODEL,
    MODELS_DIR, FEATURES_FILE
)


class FeatureExtractor:
    """Extract features from images using pre-trained CNN."""
    
    def __init__(self, model_name=FEATURE_EXTRACTION_MODEL):
        self.model_name = model_name
        self.model = None
        self.preprocess_fn = None
        self.feature_shape = None
        self._build_model()
    
    def _build_model(self):
        """Build feature extraction model."""
        if self.model_name == "ResNet50":
            base_model = ResNet50(weights='imagenet')
            # Remove the last classification layer
            self.model = Model(
                inputs=base_model.input,
                outputs=base_model.layers[-2].output
            )
            self.preprocess_fn = resnet_preprocess
            self.feature_shape = 2048
            
        elif self.model_name == "VGG16":
            base_model = VGG16(weights='imagenet')
            self.model = Model(
                inputs=base_model.input,
                outputs=base_model.layers[-2].output
            )
            self.preprocess_fn = vgg_preprocess
            self.feature_shape = 4096
            
        elif self.model_name == "InceptionV3":
            base_model = InceptionV3(weights='imagenet')
            self.model = Model(
                inputs=base_model.input,
                outputs=base_model.layers[-2].output
            )
            self.preprocess_fn = inception_preprocess
            self.feature_shape = 2048
        
        else:
            raise ValueError(f"Unknown model: {self.model_name}")
        
        print(f"Feature extractor initialized: {self.model_name}")
        print(f"Feature shape: {self.feature_shape}")
    
    def load_and_preprocess_image(self, image_path):
        """Load and preprocess a single image."""
        try:
            # Load image
            img = Image.open(image_path).convert('RGB')
            
            # Resize
            img = img.resize(IMAGE_SIZE)
            
            # Convert to array
            img_array = np.array(img)
            
            # Add batch dimension
            img_array = np.expand_dims(img_array, axis=0)
            
            # Preprocess for specific model
            img_array = self.preprocess_fn(img_array)
            
            return img_array
        
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None
    
    def extract_features(self, image_path):
        """Extract features from a single image."""
        img_array = self.load_and_preprocess_image(image_path)
        
        if img_array is None:
            return None
        
        # Extract features
        features = self.model.predict(img_array, verbose=0)
        
        # Flatten features
        features = features.reshape(-1)
        
        return features
    
    def extract_features_batch(self, image_ids, images_dir=IMAGES_DIR, batch_size=32):
        """Extract features from multiple images."""
        features_dict = {}
        
        print(f"Extracting features from {len(image_ids)} images...")
        
        for i in tqdm(range(0, len(image_ids), batch_size)):
            batch_ids = image_ids[i:i + batch_size]
            batch_images = []
            valid_ids = []
            
            # Load and preprocess batch
            for img_id in batch_ids:
                img_path = images_dir / f"{img_id}.jpg"
                img_array = self.load_and_preprocess_image(img_path)
                
                if img_array is not None:
                    batch_images.append(img_array)
                    valid_ids.append(img_id)
            
            if batch_images:
                # Concatenate batch
                batch_array = np.vstack(batch_images)
                
                # Extract features for batch
                batch_features = self.model.predict(batch_array, verbose=0)
                
                # Store features
                for img_id, features in zip(valid_ids, batch_features):
                    features_dict[img_id] = features.reshape(-1)
        
        print(f"Features extracted for {len(features_dict)} images")
        
        return features_dict
    
    def save_features(self, features_dict, filepath=FEATURES_FILE):
        """Save extracted features to disk."""
        with open(filepath, 'wb') as f:
            pickle.dump(features_dict, f)
        print(f"Features saved to {filepath}")
    
    def load_features(self, filepath=FEATURES_FILE):
        """Load features from disk."""
        with open(filepath, 'rb') as f:
            features_dict = pickle.load(f)
        print(f"Features loaded from {filepath}")
        return features_dict


def extract_all_features(captions_dict, model_name=FEATURE_EXTRACTION_MODEL):
    """Extract features for all images in the dataset."""
    extractor = FeatureExtractor(model_name=model_name)
    
    # Get all image IDs
    image_ids = list(captions_dict.keys())
    
    # Extract features
    features_dict = extractor.extract_features_batch(image_ids)
    
    # Save features
    extractor.save_features(features_dict)
    
    return features_dict


if __name__ == "__main__":
    from data_preprocessing import CaptionPreprocessor
    
    # Load captions to get image IDs
    preprocessor = CaptionPreprocessor()
    captions_dict = preprocessor.load_captions()
    
    # Extract features
    print("Starting feature extraction...")
    features = extract_all_features(captions_dict)
    
    print(f"\nFeature extraction complete!")
    print(f"Total features: {len(features)}")
    
    # Show sample
    sample_id = list(features.keys())[0]
    print(f"\nSample features for {sample_id}:")
    print(f"Shape: {features[sample_id].shape}")
    print(f"Sample values: {features[sample_id][:5]}")