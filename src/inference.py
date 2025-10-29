"""Inference utilities for generating captions."""

from pathlib import Path
from tensorflow import keras
import numpy as np

from config import MODELS_DIR, TOKENIZER_FILE
from data_preprocessing import CaptionPreprocessor
from feature_extraction import FeatureExtractor
from model import InferenceModel


class CaptionGenerator:
    """Generate captions for new images."""
    
    def __init__(self, model_path=None, tokenizer_path=TOKENIZER_FILE):
        """Initialize caption generator."""
        
        if model_path is None:
            model_path = MODELS_DIR / 'best_model.h5'
        
        print("Loading model and tokenizer...")
        
        # Load model
        self.model = keras.models.load_model(model_path)
        
        # Load tokenizer
        self.preprocessor = CaptionPreprocessor()
        self.preprocessor.load_tokenizer(tokenizer_path)
        
        # Create feature extractor
        self.feature_extractor = FeatureExtractor()
        
        # Create inference model
        self.inference_model = InferenceModel(
            self.model,
            self.preprocessor.tokenizer,
            self.preprocessor.max_length
        )
        
        print("Caption generator ready!")
    
    def generate_caption(self, image_path, beam_search=False, beam_width=3):
        """Generate caption for an image."""
        
        # Extract features
        features = self.feature_extractor.extract_features(image_path)
        
        if features is None:
            return "Error: Could not process image"
        
        # Generate caption
        if beam_search:
            caption = self.inference_model.predict_caption_beam_search(
                features, beam_width=beam_width
            )
        else:
            caption = self.inference_model.predict_caption(features)
        
        return caption
    
    def generate_captions_batch(self, image_paths, beam_search=False):
        """Generate captions for multiple images."""
        captions = []
        
        for img_path in image_paths:
            caption = self.generate_caption(img_path, beam_search=beam_search)
            captions.append({
                'image': str(img_path),
                'caption': caption
            })
        
        return captions


def predict_single_image(image_path, model_path=None, beam_search=False):
    """Standalone function to predict caption for a single image."""
    
    generator = CaptionGenerator(model_path)
    caption = generator.generate_caption(image_path, beam_search=beam_search)
    
    return caption


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate image captions')
    parser.add_argument('--image', type=str, required=True, help='Path to image')
    parser.add_argument('--model', type=str, default=None, help='Path to model')
    parser.add_argument('--beam-search', action='store_true', help='Use beam search')
    parser.add_argument('--beam-width', type=int, default=3, help='Beam width')
    
    args = parser.parse_args()
    
    # Generate caption
    print(f"\nGenerating caption for: {args.image}")
    
    generator = CaptionGenerator(args.model)
    caption = generator.generate_caption(
        args.image,
        beam_search=args.beam_search,
        beam_width=args.beam_width
    )
    
    print(f"\nGenerated Caption: {caption}")
    print("\n" + "="*50)